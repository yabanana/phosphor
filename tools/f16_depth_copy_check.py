#!/usr/bin/env python3
"""F16 ticket 23b: the backend of the depth-copy keys of tools/f16_keys/23b.py (`depth-copy`, `depth-copy@overflow`, ...).

  python3 -I tools/f16_depth_copy_check.py BINARY OUTDIR RIG [--control meshlet-depth]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_depth_copy_check.sh while it holds the GPU lock, so this
file takes no lock.  It runs exactly ONE renderer process: the Sponza fixture of the ticket (1280x720, 8 frames, checks at the frames
3 and 7 of `--debug-opaque-depth 4`) with the rig's tokens, and judges the `DEPTHCOPY` lines of its log and the two report fields of
ticket 03.

  RIG      meshlet | overflow | rt | temporal | f14 | async | transients | apple9
  control  meshlet-depth (rig overflow only): the copy reads the depth version that precedes the overflow fallback, so every check
           must print FAIL (the gate is "failed" = exit 1, which is what the runner requires of a control)

Exit status: 0 gate met, 1 gate failed, 2 usage (unknown rig or control, control with another rig, Sponza not found), 3 invalid run
(timeout, signal, a return code or EXIT line that disagrees, fallback pipelines, no report, forced Apple9 not effective, forced
overflow not forced).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner refuses exit 0 without it).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_band  # noqa: E402
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 240  # below the runner's 300 s: a hung renderer is never orphaned by the runner's timeout
USAGE = "usage: f16_depth_copy_check.py BINARY OUTDIR RIG [--control meshlet-depth]"

RIGS = {
    "meshlet": [],
    "overflow": ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"],
    "rt": ["--rt", "on", "--shadows", "rt", "--lighting", "restir"],
    "temporal": ["--upscaler", "temporal"],
    "f14": ["--atmosphere", "on", "--fog", "on", "--clouds", "on"],
    "async": ["--debug-async-compute"],
    "transients": ["--debug-graph-transients"],
    "apple9": ["--force-family", "apple9"],
}
CONTROLS = {"meshlet-depth": ["--debug-opaque-depth-corrupt", "meshlet-depth"]}

FRAMES = 8
EXPECTED_CHECK_FRAMES = [3, 7]  # (f + 1) % 4 == 0 for f < 8: opaqueDepthCheckFrame(f, 4)
EXPECTED_BYTES = 1280 * 720 * 4

DEPTHCOPY_LINE = re.compile(r"^DEPTHCOPY frame (\d+) \| (?:absent|texels (\d+) x (\d+) \| mismatches (\d+) \| (PASS|FAIL))\s*$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")


def fixture(binary, sponza):
    """The fixture of the ticket, in its order (the rig tokens replace an option in place or are appended)."""
    return [str(binary), "--scene", str(sponza), "--bench", "4", "--render-path", "visibility", "--geometry-path", "mesh",
            "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
            "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", str(FRAMES),
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync",
            "--debug-opaque-depth", "4"]


def build_command(binary, outdir, rig, control, sponza):
    command = f16_check.replace_options(fixture(binary, sponza), RIGS[rig])
    if control:
        command += CONTROLS[control]
    return command + ["--report", str(pathlib.Path(outdir) / "report.json")]


def sponza_path():
    given = os.environ.get("F16_SPONZA")
    path = pathlib.Path(given) if given else f16_band.default_sponza()
    return path if path is not None and path.is_file() else None


def parse_depthcopy(text):
    """(check lines, absent frames): a check line is (frame, width, height, mismatches, verdict)."""
    checks, absent = [], []
    for line in text.splitlines():
        match = DEPTHCOPY_LINE.match(line)
        if not match:
            continue
        frame = int(match.group(1))
        if match.group(2) is None:
            absent.append(frame)
        else:
            checks.append((frame, int(match.group(2)), int(match.group(3)), int(match.group(4)), match.group(5)))
    return checks, absent


def read_report_file(outdir):
    try:
        return f16_check.read_report(outdir)
    except (OSError, ValueError):
        return None


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def judge(rig, control, returncode, text, report):
    """(verdict, reason, checks, absent): the whole decision on the log and the report of one run."""
    checks, absent = parse_depthcopy(text)
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if returncode is None:
        return EXIT_INVALID, f"the renderer timed out after {TIMEOUT_SECONDS} s", checks, absent
    if returncode < 0 or returncode > 1:
        return EXIT_INVALID, f"return code {returncode}", checks, absent
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return EXIT_INVALID, f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}", checks, absent
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        return EXIT_INVALID, f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines", checks, absent
    if report is None:
        return EXIT_INVALID, "no readable report.json", checks, absent
    if rig == "apple9":
        effective = str(((report.get("hardware") or {}).get("effective_capabilities", ""))).lower()
        if "apple9" not in effective:
            return EXIT_INVALID, "hardware.effective_capabilities is not apple9", checks, absent
    if rig == "overflow":
        without = "\n".join(line for line in text.splitlines() if not line.startswith("DEPTHCOPY"))
        problems = f16_check.overflow_problems(returncode, without, report, FRAMES)
        if problems:
            return EXIT_INVALID, "forced overflow: " + "; ".join(problems), checks, absent
    elif returncode == 1 and not any(verdict == "FAIL" for *_, verdict in checks):
        return EXIT_INVALID, "exit 1 without a DEPTHCOPY ... | FAIL line", checks, absent

    reasons = []
    frames = [c[0] for c in checks]
    if frames != EXPECTED_CHECK_FRAMES:
        reasons.append(f"check frames {frames}, expected {EXPECTED_CHECK_FRAMES}")
    if absent:
        reasons.append(f"the copy was absent on frames {absent}")
    for frame, width, height, mismatches, verdict in checks:
        if (width, height) != (1280, 720):
            reasons.append(f"frame {frame}: texels {width} x {height}, expected 1280 x 720")
        if mismatches != 0 or verdict != "PASS":
            reasons.append(f"frame {frame}: mismatches {mismatches} | {verdict}")
    transparency = report.get("transparency") or {}
    if transparency.get("opaque_depth_bytes") != EXPECTED_BYTES:
        reasons.append(f"transparency.opaque_depth_bytes is {transparency.get('opaque_depth_bytes')}, expected {EXPECTED_BYTES}")
    if transparency.get("opaque_depth_deferred_frames_total") != 0:
        reasons.append("transparency.opaque_depth_deferred_frames_total is "
                       f"{transparency.get('opaque_depth_deferred_frames_total')}, expected 0")
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons), checks, absent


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
        return f"unknown control {control!r} (meshlet-depth)"
    if control is not None and rig != "overflow":
        return "the control meshlet-depth is defined for the rig overflow only"
    return binary, outdir, rig, control


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    sponza = sponza_path()
    if sponza is None:
        print(f"{USAGE}\nerror: Sponza not found (set F16_SPONZA to assets/sponza/Sponza.gltf of the main checkout)", file=sys.stderr)
        return EXIT_USAGE
    try:
        return run(binary, pathlib.Path(outdir), rig, control, sponza)
    except Exception as error:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        reason = f"{type(error).__name__}: {error}"
        print(f"depth-copy rig {rig}: backend crashed: {reason}", file=sys.stderr)
        try:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            write_summary(outdir, {"rig": rig, "control": control, "exit": EXIT_INVALID, "returncode": None, "check_frames": [],
                                   "absent_frames": [], "mismatches": [], "opaque_depth_bytes": None,
                                   "opaque_depth_deferred_frames_total": None, "reason": reason})
        except Exception as write_error:  # the exit status still says invalid; the runner then refuses the missing summary too
            print(f"depth-copy: cannot write summary.json: {type(write_error).__name__}: {write_error}", file=sys.stderr)
        return EXIT_INVALID


def run(binary, outdir, rig, control, sponza):
    """One renderer process and its verdict; any exception is turned into an invalid run by main."""
    outdir.mkdir(parents=True, exist_ok=True)
    command = build_command(binary, outdir, rig, control, sponza)
    log = outdir / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS, check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    text = log.read_text(errors="replace")
    report = read_report_file(outdir)
    verdict, reason, checks, absent = judge(rig, control, returncode, text, report)
    transparency = (report or {}).get("transparency") or {}
    write_summary(outdir, {
        "rig": rig,
        "control": control,
        "exit": verdict,
        "returncode": returncode,
        "check_frames": [c[0] for c in checks],
        "absent_frames": absent,
        "mismatches": [c[3] for c in checks],
        "opaque_depth_bytes": transparency.get("opaque_depth_bytes") if report is not None else None,
        "opaque_depth_deferred_frames_total": transparency.get("opaque_depth_deferred_frames_total") if report is not None else None,
        "reason": reason,
    })
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"depth-copy rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
